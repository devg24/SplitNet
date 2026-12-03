"""Generate paper and slide assets from the frozen extension CSVs; no inference."""
from pathlib import Path
import csv, json, shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from splitnet._paths import PROJECT_ROOT
ROOT = PROJECT_ROOT
def rows(path):
 with (ROOT/path).open() as f:return list(csv.DictReader(f))
def tex_table(name,headers,data,cols):
 lines=[r'\begin{tabular}{'+cols+'}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
 lines += [' & '.join(map(str,r))+r' \\' for r in data]
 lines += [r'\bottomrule',r'\end{tabular}']
 (ROOT/'report/tables'/name).write_text('\n'.join(lines)+'\n')
VGG_COLOR,VIT_COLOR,LIGHT='#1170aa','#c2602f','#9cc3e4'
def attacker_identity_figure(reid):
 """Left: VGG attacker duration by split. Right: identification vs SSIM for both models."""
 attack={(r['pool'],r['decoder'],int(r['max_epochs'])):float(r['ssim']) for r in rows('results/vgg/attacker_duration/metrics.csv')}
 controls={r['control']:float(r['ssim']) for r in rows('results/vgg/controls/controls.csv')}
 v49={r['check']:r for r in rows('results/vit/reconstruction/tokens_49/results.csv')}
 vit_ssim={k:float(next(r for r in rows('results/vit/reconstruction/epochs_120/metrics.csv') if r['split']=='test' and r['keep']==str(k) and r['attacker']=='decoder')['ssim']) for k in [196,147,98]}
 vit_ssim[49]=float(v49['new_49_decoder_ssim_max120']['value'])
 pools=[f'pool{i}' for i in range(1,6)]
 fig,axes=plt.subplots(1,2,figsize=(10,3.5))
 ax=axes[0];x=range(1,6)
 for epochs,color in ((8,LIGHT),(120,VGG_COLOR)):
  y=[attack[p,'clean',epochs] for p in pools]
  ax.plot(x,y,'o-',color=color,lw=2,ms=6,label=f'{epochs}-epoch attacker')
 ax.axhline(controls['class_mean_vgg_predicted'],color='#6b7280',ls='--',lw=1)
 ax.text(1.05,controls['class_mean_vgg_predicted']+0.03,'class-mean image (no attack)',fontsize=8,color='#4b5563')
 ax.set(xlabel='VGG split point',ylabel='TEST reconstruction SSIM',ylim=(0,1),xticks=list(x),xticklabels=[f'Pool {i}' for i in x])
 ax.set_title('Longer training: shallow splits leak more; Pool 5 does not move',fontsize=9)
 ax.legend(fontsize=8,frameon=False,loc='upper right')
 ax=axes[1]
 vgg_pts=[(attack[p,'clean',120],reid[f'{p}_clean'],f'P{i}') for i,p in enumerate(pools,1)]
 vit_pts=[(vit_ssim[k],reid[f'{k}_tokens'],str(k)) for k in [196,147,98,49]]
 ax.scatter([a for a,_,_ in vgg_pts],[b for _,b,_ in vgg_pts],color=VGG_COLOR,s=46,label='VGG (120 epochs, clean)',zorder=4,edgecolor='white',linewidth=1.5)
 ax.scatter([a for a,_,_ in vit_pts],[b for _,b,_ in vit_pts],color=VIT_COLOR,s=46,marker='s',label='ViT, labeled by tokens (120 epochs)',zorder=3,edgecolor='white',linewidth=1.5)
 offsets={'P1':(-6,-14),'P2':(-4,-14),'P3':(6,-4),'P4':(6,2),'P5':(6,4),'196':(4,8),'147':(-6,18),'98':(-12,8),'49':(-6,8)}
 for a,b,label in vgg_pts+vit_pts:ax.annotate(label,(a,b),xytext=offsets[label],textcoords='offset points',fontsize=8,color='#1f2937')
 ax.axhline(100/512,color='#6b7280',ls='--',lw=1);ax.text(0.5,3,'chance (0.2%)',fontsize=8,color='#4b5563')
 ax.set(xlabel='TEST reconstruction SSIM',ylabel='Rank-1 re-identification (%)',xlim=(0,1),ylim=(-3,118))
 ax.set_title('Identification collapses only between Pool 3 and Pool 4',fontsize=9)
 ax.legend(fontsize=8,frameon=False,loc='center right')
 for a in axes:a.grid(alpha=.2);a.spines[['top','right']].set_visible(False)
 fig.tight_layout();fig.savefig(ROOT/'report/figures/attacker_identity.png',dpi=210);plt.close(fig)
 shutil.copy2(ROOT/'report/figures/attacker_identity.png',ROOT/'slides/source/figures/attacker_identity.png')
def main():
 acc=rows('results/vit/accuracy_full/accuracy.csv')
 tex_table('vit_accuracy.tex',['Patch tokens','Bytes','Accuracy (\\%)','Drop (pp)'],[(r['case'],f"{int(r['tensor_bytes']):,}",f"{float(r['accuracy_pct']):.2f}",r['drop_vs_196_pts'] or '--') for r in acc if r['case']!='full_fp32'],'lrrr')
 privacy={e:rows(f'results/vit/reconstruction/epochs_{e}/metrics.csv') for e in [20,60,120]}
 def metric(e,k):return next(r for r in privacy[e] if r['split']=='test' and r['keep']==str(k) and r['attacker']=='decoder')
 training=json.loads((ROOT/'results/vit/reconstruction/epochs_120/training.json').read_text())
 reid={r['setting']:float(r['rank1_pct']) for r in rows('results/comparison/reidentification/reid.csv')}
 v49={r['check']:r for r in rows('results/vit/reconstruction/tokens_49/results.csv')}
 vit_rows=[(k,*[f"{float(metric(e,k)['ssim']):.4f}" for e in [20,60,120]],f"{float(metric(120,k)['psnr_db']):.2f}",training[str(k)]['best_epoch'],f"{reid[f'{k}_tokens']:.1f}") for k in [196,147,98]]
 vit_rows.append(('49$^\\dagger$',*[f"{float(v49[f'new_49_decoder_ssim_max{e}']['value']):.4f}" for e in [20,60,120]],f"{float(v49['new_49_decoder_psnr_max120']['value']):.2f}",v49['new_49_decoder_ssim_max120']['selected_epoch'],f"{reid['49_tokens']:.1f}"))
 tex_table('vit_privacy.tex',['Tokens','SSIM 20','SSIM 60','SSIM 120','PSNR 120','Epoch','Re-ID (\\%)'],vit_rows,'lrrrrrr')
 attacker_identity_figure(reid)
 policy=rows('results/networking/adaptive/t4_replay/summary.csv')
 labels={'fixed-49':'Fixed 49','fixed-98':'Fixed 98','fixed-147':'Fixed 147','fixed-196':'Fixed 196','bandwidth-100ms':'Bandwidth','escalate-100ms-t0.835':'Escalation'}
 tex_table('policy.tex',['Trace','Policy','Images','Accuracy (\\%)','Miss (\\%)','Time miss (\\%)','Mean kB'],[(r['trace'].replace('_test','').upper(),labels[r['policy']],r['images'],r['accuracy_pct'],r['miss_pct'],r['time_miss_pct_secondary'],r['mean_kb']) for r in policy],'llrrrrr')
 static=rows('results/networking/static/t4_estimate/summary.csv')
 tex_table('static_hardware.tex',['Model','Case','CPU cloud p50','T4 estimate p50'],[(model.upper(),case.replace('-',' '),r['cpu_cloud_p50_ms'],r['t4_cloud_p50_ms']) for model in ['vgg','vit'] for case in (['raw','pool5-fp16','local'] if model=='vgg' else ['raw','49','local']) for r in static if r['profile']=='bandwidth_limited' and r['model']==model and r['case']==case],'llrr')
 fig,axes=plt.subplots(1,2,figsize=(10,3.4))
 for e,color in zip([20,60,120],['#005e77','#718248','#b06737']):
  axes[0].plot([196,147,98],[float(metric(e,k)['ssim']) for k in [196,147,98]],'o-',label=f'{e} epochs',color=color)
 for k,color in zip([196,147,98],['#005e77','#718248','#b06737']):
  h=training[str(k)]['history'];axes[1].plot([x['epoch'] for x in h],[x['tuning_mse'] for x in h],label=f'{k} tokens',color=color)
 axes[0].set(xlabel='Retained patch tokens (+ CLS)',ylabel='TEST reconstruction SSIM',ylim=(0,1));axes[0].set_xticks([98,147,196]);axes[0].invert_xaxis()
 axes[1].set(xlabel='Epoch',ylabel='Tuning MSE')
 for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.tight_layout();fig.savefig(ROOT/'report/figures/vit_training.png',dpi=210);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(10,3.6))
 for ax,trace in zip(axes,['step_test','lte_test']):
  for r in policy:
   if r['trace']!=trace:continue
   fixed=r['policy'].startswith('fixed');color='#718096' if fixed else ('#005e77' if r['policy']=='bandwidth-100ms' else '#b06737')
   ax.scatter(float(r['miss_pct']),float(r['accuracy_pct']),color=color,s=40)
   ax.annotate(labels[r['policy']],(float(r['miss_pct']),float(r['accuracy_pct'])),xytext=((-28,-16) if r['policy']=='escalate-100ms-t0.835' and trace=='step_test' else (5,12) if r['policy']=='fixed-147' else (4,-12) if r['policy']=='fixed-98' else (4,5)),textcoords='offset points',fontsize=8)
  ax.set(title=trace.replace('_test','').upper(),xlabel='Requests exceeding 100 ms (%)',ylabel='Accuracy on processed images (%)',xlim=(-2,115),ylim=(80,89));ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(ROOT/'report/figures/policy_tradeoff.png',dpi=210);plt.close(fig)
 shutil.copy2(ROOT/'results/vit/reconstruction/epochs_120/test_examples.png',ROOT/'report/figures/vit_reconstruction_examples.png')
 for n in ['vit_training.png','policy_tradeoff.png','vit_reconstruction_examples.png']:shutil.copy2(ROOT/'report/figures'/n,ROOT/'slides/source/figures'/n)
 print('Generated extension tables and figures from frozen CSVs.')
if __name__=='__main__':main()
